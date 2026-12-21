"""Portable CPU preparation of an experimental native-domain shell reference fork."""

import argparse
import hashlib
import json
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np

from cardioforger.components.leaflet_shell import ShellMesh, options_identity
from cardioforger.components.shell_bench import build, default_args
from cardioforger.components.shell_embedding import (
    embed_reference,
    native_frame,
    reference_chart_quality,
)
from cardioforger.components.shell_support_bindings import prepare_shell_support_bindings
from cardioforger.core.hashing import file_sha256
from cardioforger.flow.coarse_flow_geometry import _rim, load_coarse_flow_geometry
from cardioforger.flow.connected_flow_geometry import (
    aortic_root_extension,
    material_block_boundary,
    validate_closed_genus_zero,
)
from cardioforger.flow.leaflet_domain import leaflet_domain_report
from cardioforger.valves.native_surface_bindings import NativeSurfaceBindings
from cardioforger.valves.valve_geometry import _shell_vertex_normals, load_valve_geometry

_SCHEMA = "native-domain-shell-reference-bundle-v1"


def _array_hash(arrays):
    digest = hashlib.sha256()
    for key, value in sorted(arrays.items()):
        value = np.ascontiguousarray(value)
        digest.update(str((key, value.shape, value.dtype.str)).encode())
        digest.update(value.tobytes())
    return digest.hexdigest()


def _source_hash(source):
    digest = hashlib.sha256(str((source.shape, source.dtype.str)).encode())
    digest.update(np.ascontiguousarray(source).tobytes())
    return digest.hexdigest()


def _reference_wall(mechanics_path, coarse_geometry_path):
    geometry = load_coarse_flow_geometry(coarse_geometry_path)
    if file_sha256(mechanics_path) != geometry.provenance["source_case_sha256"]:
        raise ValueError("Coarse topology and mechanics case source identity differ")
    with np.load(mechanics_path, allow_pickle=False) as case:
        source = case["initial_position"]
        cells, tags = case["cells"], case["parameters"][:, 10].astype(int)
        native_surface, surface_ids = case["triangles"], case["surface_ids"]
    if source.dtype != np.float64 or not np.isfinite(source).all():
        raise ValueError("Finite FP64 native reference required")
    if source.shape != geometry.reference_source_nodes_m.shape:
        raise ValueError("Coarse topology/source node layout differs")
    fluid = geometry.source_node_ids[geometry.triangles]
    groups = geometry.boundary_group_ids
    block, _ = material_block_boundary(source, cells, np.flatnonzero(tags == 37))
    caps = fluid[np.isin(groups, (1, 3))]
    keys = {tuple(sorted(face)) for face in caps}
    if not keys.issubset({tuple(sorted(face)) for face in block}):
        raise ValueError("MV sections must be exact source block faces")
    side = block[[tuple(sorted(face)) not in keys for face in block]]
    keep = ~np.isin(groups, (1, 3))
    faces = np.concatenate((fluid[keep], side))
    output_groups = np.r_[groups[keep], np.zeros(len(side), dtype=np.int64)]
    proximal = fluid[groups == 2]
    root, _, added, distal, _ = aortic_root_extension(
        source, cells, tags, native_surface, surface_ids, proximal
    )
    keep = output_groups != 2
    faces = np.concatenate((faces[keep], root[added]))
    output_groups = np.r_[output_groups[keep], np.where(distal[added], 2, 0)]
    topology = validate_closed_genus_zero(faces)
    tri = source[faces]
    signed_volume = np.einsum("ij,ij->", tri[:, 0], np.cross(tri[:, 1], tri[:, 2])) / 6
    if signed_volume <= 0:
        raise ValueError("Native connected reference must have positive oriented volume")
    return (
        source,
        faces,
        output_groups,
        root[added],
        proximal,
        geometry.source_node_ids[_rim(geometry.triangles[groups == 1])],
        {
            "topology": topology,
            "signed_volume_m3": float(signed_volume),
            "coarse_coordinates_used": False,
            "coarse_reference_max_difference_m": float(
                abs(source - geometry.reference_source_nodes_m).max()
            ),
            "scope": "Source blocks37 and35/attached39 assumed fluid; no measured lumen claim",
        },
    )


def _insertion_definition(definition, source, initialization):
    """Pose prepared anatomy landmarks for a NEW reference, never an old trajectory."""
    old = definition.annulus.interpolate(definition.reference_source_nodes_m)
    new = definition.annulus.interpolate(source)
    u, _, vh = np.linalg.svd((old - old.mean(0)).T @ (new - new.mean(0)))
    rotation = u @ np.diag([1, 1, np.linalg.det(u @ vh)]) @ vh
    vertices = (definition.vertices_m - old.mean(0)) @ rotation + new.mean(0)
    ids = definition.annulus.vertex_ids
    vertices[ids] = new + (definition.vertices_m[ids] - old) @ rotation
    if definition.roots is not None:
        roots = definition.roots
        vertices[roots.vertex_ids] = (
            roots.interpolate(source)
            + (
                definition.vertices_m[roots.vertex_ids]
                - roots.interpolate(definition.reference_source_nodes_m)
            )
            @ rotation
        )
    if len(definition.chord_attachment_vertex_ids):
        parents = definition.chord_attachment_shell_vertex_ids
        normals = _shell_vertex_normals(vertices, definition.triangles)
        vertices[definition.chord_attachment_vertex_ids] = (
            vertices[parents] + definition.chord_attachment_offsets_m[:, None] * normals[parents]
        )
    return replace(
        definition,
        vertices_m=vertices,
        reference_source_nodes_m=source,
        pressure_normal=definition.pressure_normal @ rotation,
        provenance={**definition.provenance, "native_reference_insertion": initialization},
    )


@dataclass(frozen=True)
class NativeShellValve:
    mesh: ShellMesh
    fixed_bindings: NativeSurfaceBindings
    anchor_bindings: NativeSurfaceBindings | None
    fixed_vertex_ids: np.ndarray
    annulus_center_m: np.ndarray
    annulus_frame_rows: np.ndarray
    annulus_source_node_ids: np.ndarray
    annulus_source_weights: np.ndarray
    annulus_reference_points_m: np.ndarray
    material: dict
    options: dict
    metadata: dict


@dataclass(frozen=True)
class NativeShellBundle:
    reference_source_nodes_m: np.ndarray
    closed_wall_triangles: np.ndarray
    physical_face_mask: np.ndarray
    group_ids: np.ndarray
    valves: dict
    fingerprint: str
    metadata: dict


def prepare_native_shell_bundle(
    mechanics_path,
    coarse_geometry_path,
    valve_directory,
    *,
    output_directory,
    preset="v3",
    insertion_source_positions=None,
    insertion_time_s=None,
    insertion_provenance=None,
):
    """Prepare a new physical reference; preserve earlier attempts by refusing overwrite."""
    if preset != "v3":
        raise ValueError(
            "Native reference qualification currently requires explicit smooth presetv3"
        )
    output = Path(output_directory)
    if output.exists() and any(output.iterdir()):
        raise ValueError("Preserve prior preparations; choose an empty output directory")
    output.mkdir(parents=True, exist_ok=True)
    source, faces, groups, root_faces, proximal, mv_rim, wall_metadata = _reference_wall(
        mechanics_path, coarse_geometry_path
    )
    original_source = source
    initialization = {
        "mode": "case-reference-initialization",
        "accepted_time_s": 0.0,
        "original_source_reference_sha256": _source_hash(original_source),
        "initial_shell_velocity_m_s": 0.0,
        "initial_applied_pressure_pa": 0.0,
        "initial_applied_preload": "zero applied load; internal strain/contact may exist",
        "retained": "Distinct AV material reference and start positions",
        "transferred_leaflet_history": False,
    }
    if insertion_source_positions is not None:
        inserted = np.asarray(insertion_source_positions)
        provenance = json.loads(json.dumps(insertion_provenance or {}, allow_nan=False))
        hashes = [
            provenance.get(key) for key in ("source_frame_sha256", "source_checkpoint_sha256")
        ]
        if (
            inserted.dtype != np.float64
            or inserted.shape != source.shape
            or not np.isfinite(inserted).all()
            or insertion_time_s is None
            or not np.isfinite(insertion_time_s)
            or not any(
                isinstance(value, str)
                and len(value) == 64
                and all(c in "0123456789abcdef" for c in value)
                for value in hashes
            )
        ):
            raise ValueError(
                "Insertion requires finite FP64 accepted anatomy, clock and source file hash"
            )
        source = inserted.copy()
        initialization.update(
            {
                "mode": "experimental-zero-applied-load-native-insertion",
                "accepted_time_s": float(insertion_time_s),
                "source_provenance": provenance,
                "anatomical_landmark_pose": (
                    "Annular rigid transport plus exact native annulus/root source offsets"
                ),
                "physical_fork": (
                    "New material reference at accepted anatomy; "
                    "not equilibrated physiological preload"
                ),
                "ramp": "New shell load ramp; no prior shell ramp/history carried",
            }
        )
        tri = source[faces]
        volume = np.einsum("ij,ij->", tri[:, 0], np.cross(tri[:, 1], tri[:, 2])) / 6
        if volume <= 0 or not np.isfinite(volume):
            raise ValueError("Insertion anatomy requires positive oriented connected lumen volume")
        wall_metadata = {
            **wall_metadata,
            "signed_volume_m3": float(volume),
            "coordinate_reference": "accepted insertion anatomy",
        }
    elif insertion_time_s is not None or insertion_provenance is not None:
        raise ValueError("Insertion clock/provenance requires explicit insertion anatomy")
    initialization["new_source_reference_sha256"] = _source_hash(source)
    arrays = {
        "reference_source_nodes_m": source,
        "closed_wall_triangles": faces,
        "physical_face_mask": groups == 0,
        "group_ids": groups,
    }
    metadata = {
        "identity": _SCHEMA,
        "preset": preset,
        "case_sha256": file_sha256(mechanics_path),
        "coarse_geometry_sha256": file_sha256(coarse_geometry_path),
        "reference_source_sha256": _source_hash(source),
        "wall": wall_metadata,
        "initialization": initialization,
        "valves": {},
        "qualification": "experimental reference/kinematics only; dynamics/contact/flow pending",
    }
    for name in ("aortic", "mitral"):
        definition_path = Path(valve_directory) / f"{name}.npz"
        definition = load_valve_geometry(definition_path)
        if not np.array_equal(original_source, definition.reference_source_nodes_m):
            raise ValueError(f"{name} definition/mechanics reference arrays differ")
        if insertion_source_positions is not None:
            definition = _insertion_definition(definition, source, initialization)
        args = default_args(name, "cpu", preset)
        shell, mesh, _ = build(name, args, [1.0])
        options, material = options_identity(shell.options), asdict(shell.material)
        bench_radius = options["wall_radius_m"]
        options["wall_radius_m"] = None
        thickness = options["thickness_m"]
        half_thickness = thickness * float(mesh.thickness_scale[mesh.fixed].max()) / 2
        center, frame, annulus = native_frame(definition)
        terms = None
        if name == "aortic":
            distal = (source[faces[groups == 2]] - center) @ frame.T
            height = float(distal[..., 2].min() - annulus[:, 2].max() - half_thickness)
            terms = {
                "distal_min_z_m": float(distal[..., 2].min()),
                "annulus_max_z_m": float(annulus[:, 2].max()),
                "fixed_max_half_thickness_m": half_thickness,
                "assumed_commissure_height_m": height,
                "rule": (
                    "available distal minimum minus annular maximum minus physical half thickness; "
                    "generated prior, not measured tissue height"
                ),
            }
            local, embedding = embed_reference(
                mesh,
                definition,
                root_vertices_m=source,
                root_triangles=root_faces,
                root_source_node_ids=np.arange(len(source)),
                proximal_cap_source_triangles=proximal,
                commissure_height_m=height,
                attachment_mid_surface_inset_m=half_thickness,
                extend_profile_below_attachment=True,
            )
        else:
            local, embedding = embed_reference(
                mesh,
                definition,
                annulus_source_node_ids=mv_rim,
                register_mitral_commissures=True,
                attachment_mid_surface_inset_m=half_thickness,
            )
        embedding_center = np.asarray(embedding["world_center_m"])
        embedding_frame = np.asarray(embedding["world_frame_rows"])
        fixed, anchors, supports = prepare_shell_support_bindings(
            local,
            definition,
            source,
            faces[groups == 0],
            world_center_m=embedding_center,
            world_frame_rows=embedding_frame,
        )
        world = replace(
            local,
            vertices=local.vertices @ embedding_frame + embedding_center,
            start_vertices=None
            if local.start_vertices is None
            else local.start_vertices @ embedding_frame + embedding_center,
            chord_anchors=local.chord_anchors @ embedding_frame + embedding_center,
            axis=local.axis @ embedding_frame,
            center=embedding_center,
        )
        reports = {}
        for role, vertices in (
            ("reference", world.vertices),
            ("start", world.vertices if world.start_vertices is None else world.start_vertices),
        ):
            reports[role] = leaflet_domain_report(
                source,
                faces,
                vertices,
                world.triangles,
                fixed_vertex_ids=np.flatnonzero(world.fixed),
                triangle_thickness_m=thickness * world.thickness_scale[world.triangles].mean(1),
            )
            if not reports[role]["shared_domain_supported"]:
                (output / "rejected-domain.json").write_text(json.dumps(reports, indent=2))
                raise ValueError(f"{name} native reference/start extends outside source lumen")
        quality = {
            "reference": reference_chart_quality(world, require_forward_graph=name == "mitral"),
            "start": reference_chart_quality(
                world,
                world.vertices if world.start_vertices is None else world.start_vertices,
                require_forward_graph=name == "mitral",
            ),
        }
        if any(not value["quality_passed"] for value in quality.values()):
            (output / "rejected-reference-quality.json").write_text(
                json.dumps({"valve": name, "quality": quality}, indent=2)
            )
            raise ValueError(f"{name} embedded reference/start fails discrete immersion gate")
        prefix = name + "_"
        for field in (
            "vertices",
            "triangles",
            "leaflet_of_triangle",
            "fixed",
            "chords",
            "chord_anchors",
            "chord_rest_m",
            "axis",
            "center",
            "thickness_scale",
        ):
            arrays[prefix + field] = getattr(world, field)
        arrays[prefix + "start_vertices"] = (
            np.empty((0, 3)) if world.start_vertices is None else world.start_vertices
        )
        arrays[prefix + "fixed_vertex_ids"] = np.flatnonzero(world.fixed)
        arrays[prefix + "annulus_center_m"], arrays[prefix + "annulus_frame_rows"] = center, frame
        arrays[prefix + "annulus_source_node_ids"] = definition.annulus.source_node_ids
        arrays[prefix + "annulus_source_weights"] = definition.annulus.weights
        arrays[prefix + "annulus_reference_points_m"] = definition.annulus.interpolate(source)
        for role, binding in (("fixed", fixed), ("anchors", anchors)):
            if binding is not None:
                arrays.update(
                    {
                        prefix + role + "_binding_" + key: value
                        for key, value in binding.export_arrays().items()
                    }
                )
        metadata["valves"][name] = {
            "definition_sha256": file_sha256(definition_path),
            "posed_definition_fingerprint": definition.fingerprint(),
            "reference_quality": quality,
            "embedding": embedding,
            "supports": supports,
            "material": material,
            "options": options,
            "replaced_bench_wall_radius_m": bench_radius,
            "axial_bounds": terms,
            "containment": reports,
        }
    arrays["metadata_json"] = np.array(json.dumps(metadata, sort_keys=True))
    fingerprint = _array_hash(arrays)
    arrays["fingerprint"] = np.array(fingerprint)
    archive = output / "native-shell-bundle.npz"
    np.savez(archive, **arrays)
    (output / "native-shell-bundle.json").write_text(
        json.dumps(
            {**metadata, "fingerprint": fingerprint, "archive_sha256": file_sha256(archive)},
            indent=2,
        )
        + "\n"
    )
    return load_native_shell_bundle(
        archive,
        expected_reference_source_nodes_m=source,
        expected_case_sha256=metadata["case_sha256"],
    )


def load_native_shell_bundle(
    path,
    *,
    expected_reference_source_nodes_m=None,
    expected_case_sha256=None,
    allow_unqualified_reference=False,
):
    """Load a portable bundle; verify all array/config and shared reference identities."""
    path = Path(path)
    if path.is_dir():
        path = path / "native-shell-bundle.npz"
    if path.suffix == ".json":
        manifest = json.loads(path.read_text())
        path = path.with_suffix(".npz")
        if file_sha256(path) != manifest["archive_sha256"]:
            raise ValueError("Native bundle archive hash differs from manifest")
    with np.load(path, allow_pickle=False) as archive:
        arrays = {key: archive[key].copy() for key in archive.files}
    fingerprint = str(arrays.pop("fingerprint").item())
    if fingerprint != _array_hash(arrays):
        raise ValueError("Native bundle fingerprint differs")
    metadata = json.loads(str(arrays["metadata_json"].item()))
    if metadata["identity"] != _SCHEMA:
        raise ValueError("Unknown native bundle schema")
    source = arrays["reference_source_nodes_m"]
    if (
        source.dtype != np.float64
        or source.ndim != 2
        or source.shape[1] != 3
        or not np.isfinite(source).all()
    ):
        raise ValueError("Finite FP64 bundle source required")
    source_hash = _source_hash(source)
    if source_hash != metadata["reference_source_sha256"]:
        raise ValueError("Native bundle reference source identity differs")
    if expected_reference_source_nodes_m is not None and not np.array_equal(
        source, expected_reference_source_nodes_m
    ):
        raise ValueError("Caller and bundle reference source arrays differ")
    if expected_case_sha256 is not None and metadata["case_sha256"] != expected_case_sha256:
        raise ValueError("Caller and bundle source case identity differ")
    faces, groups, mask = (
        arrays[key] for key in ("closed_wall_triangles", "group_ids", "physical_face_mask")
    )
    validate_closed_genus_zero(faces)
    if (
        faces.max() >= len(source)
        or groups.shape != (len(faces),)
        or mask.dtype != np.bool_
        or not np.array_equal(mask, groups == 0)
    ):
        raise ValueError("Native wall source topology or physical-face mask differs")
    valves = {}
    for name in ("aortic", "mitral"):
        prefix, entry = name + "_", metadata["valves"][name]
        fields = {
            field: arrays[prefix + field]
            for field in (
                "vertices",
                "triangles",
                "leaflet_of_triangle",
                "fixed",
                "chords",
                "chord_anchors",
                "chord_rest_m",
                "axis",
                "center",
                "thickness_scale",
            )
        }
        start = arrays[prefix + "start_vertices"]
        mesh = ShellMesh(**fields, start_vertices=None if not len(start) else start)
        if (
            mesh.vertices.dtype != np.float64
            or not np.isfinite(mesh.vertices).all()
            or mesh.triangles.dtype.kind not in "iu"
            or mesh.triangles.min() < 0
            or mesh.triangles.max() >= len(mesh.vertices)
            or mesh.fixed.dtype != np.bool_
            or mesh.fixed.shape != (len(mesh.vertices),)
        ):
            raise ValueError("Invalid serialized native shell mesh")
        quality = {
            "reference": reference_chart_quality(mesh, require_forward_graph=name == "mitral"),
            "start": reference_chart_quality(
                mesh,
                mesh.vertices if mesh.start_vertices is None else mesh.start_vertices,
                require_forward_graph=name == "mitral",
            ),
        }
        if (
            any(not value["quality_passed"] for value in quality.values())
            and not allow_unqualified_reference
        ):
            raise ValueError(f"{name} bundle reference/start fails discrete immersion gate")
        entry = {**entry, "loaded_reference_quality": quality}
        bindings = {}
        for role in ("fixed", "anchors"):
            marker = prefix + role + "_binding_"
            values = {
                key.removeprefix(marker): value
                for key, value in arrays.items()
                if key.startswith(marker)
            }
            bindings[role] = NativeSurfaceBindings.from_arrays(values) if values else None
            if bindings[role] is not None and (
                bindings[role].reference_source_sha256 != source_hash
                or bindings[role].source_node_count != len(source)
            ):
                raise ValueError("Native valve support/source reference identity differs")
        ids = arrays[prefix + "fixed_vertex_ids"]
        if (
            bindings["fixed"] is None
            or not np.array_equal(ids, np.flatnonzero(mesh.fixed))
            or not np.array_equal(bindings["fixed"].reference_points_m, mesh.vertices[ids])
        ):
            raise ValueError("Fixed material reference and support binding differ")
        if len(mesh.chord_anchors) and (
            bindings["anchors"] is None
            or not np.array_equal(bindings["anchors"].reference_points_m, mesh.chord_anchors)
        ):
            raise ValueError("Chord anchor reference and native root binding differ")
        annulus_ids, annulus_weights, annulus_points = (
            arrays[prefix + key]
            for key in (
                "annulus_source_node_ids",
                "annulus_source_weights",
                "annulus_reference_points_m",
            )
        )
        if not np.array_equal(
            np.einsum("ak,akj->aj", annulus_weights, source[annulus_ids]), annulus_points
        ):
            raise ValueError("Annular frame source/reference identity differs")
        valves[name] = NativeShellValve(
            mesh,
            bindings["fixed"],
            bindings["anchors"],
            ids,
            arrays[prefix + "annulus_center_m"],
            arrays[prefix + "annulus_frame_rows"],
            annulus_ids,
            annulus_weights,
            annulus_points,
            entry["material"],
            entry["options"],
            entry,
        )
    return NativeShellBundle(source, faces, mask, groups, valves, fingerprint, metadata)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mechanics", type=Path, required=True, help="Prepared mechanics directory or case NPZ"
    )
    parser.add_argument("--coarse-flow", type=Path, required=True)
    parser.add_argument("--valves", type=Path, required=True)
    parser.add_argument("--preset", choices=("v3",), default="v3")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--insertion-source-positions",
        type=Path,
        help="Source frame NPZ; explicit new material reference, not a restart",
    )
    parser.add_argument("--insertion-time-s", type=float)
    parser.add_argument(
        "--insertion-checkpoint",
        type=Path,
        help="Optional linked source checkpoint, hashed for fork provenance",
    )
    args = parser.parse_args()
    case = args.mechanics / "case.npz" if args.mechanics.is_dir() else args.mechanics
    insertion = {}
    if args.insertion_source_positions is not None:
        with np.load(args.insertion_source_positions, allow_pickle=False) as frame:
            position = frame["position"].copy()
            clock = float(frame["time_s"]) if "time_s" in frame else args.insertion_time_s
        if clock is None or (
            args.insertion_time_s is not None and abs(clock - args.insertion_time_s) > 1e-9
        ):
            raise ValueError(
                "Explicit insertion source clock is absent or differs from saved frame"
            )
        provenance = {
            "source_frame_sha256": file_sha256(args.insertion_source_positions),
            "source_frame_path": str(args.insertion_source_positions),
        }
        if args.insertion_checkpoint is not None:
            provenance.update(
                source_checkpoint_sha256=file_sha256(args.insertion_checkpoint),
                source_checkpoint_path=str(args.insertion_checkpoint),
            )
        insertion = dict(
            insertion_source_positions=position,
            insertion_time_s=clock,
            insertion_provenance=provenance,
        )
    elif args.insertion_time_s is not None or args.insertion_checkpoint is not None:
        raise ValueError("Insertion time/checkpoint requires an explicit insertion source frame")
    bundle = prepare_native_shell_bundle(
        case,
        args.coarse_flow,
        args.valves,
        output_directory=args.output,
        preset=args.preset,
        **insertion,
    )
    print(
        json.dumps(
            {
                "fingerprint": bundle.fingerprint,
                "output": str(args.output),
                "qualification": bundle.metadata["qualification"],
            }
        )
    )


if __name__ == "__main__":
    main()
