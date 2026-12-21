"""Tricuspid and pulmonary shells on the AV/MV shell machinery.

The tricuspid is built exactly like the MV shell of the selected preset (Lee-Sacks mitral
law, lock term, hinge bending, self-contact, contact friction/damping, axial chord law,
2 us explicit step) on the prepared ``tricuspid.npz`` mesh (``core/right_valves_prepare``).
The pulmonary valve is built like the rounded AV shell (aortic law, native contact wall on
the capped static root, mixed-target attachment contact, hybrid-fast forces) on the
prepared ``pulmonary.npz`` rounded geometry. Both run in their local frames with fixed
supports; world placement is ``valves.right_valve_binding``.
"""

import hashlib
from dataclasses import replace

import numpy as np
import torch

from cardioforger.components.leaflet_shell import BenchOptions, LeafletShell, ShellMesh
from cardioforger.components.shell_bench import (
    extension_options,
    material,
    mitral_contact_options,
    mitral_lock_options,
    valve_extension_options,
)

RIGHT_VALVES = ("tricuspid", "pulmonary")
ROUNDED_KEYS = (
    "root_vertices_m",
    "root_triangles",
    "root_inlet_vertex_ids",
    "root_outlet_vertex_ids",
    "attachment_leaflet_vertex_ids",
    "attachment_root_vertex_ids",
    "basal_leaflet_vertex_ids",
    "basal_root_vertex_ids",
)


def tricuspid_mesh(arrays):
    reference = np.asarray(arrays["reference_vertices_m"], float)
    start = arrays.get("start_vertices_m")
    if start is not None:
        start = np.asarray(start, float)
        if start.shape != reference.shape or not np.isfinite(start).all():
            raise ValueError(
                "Atrioventricular shell start pose must be finite and match the reference"
            )
        fixed = np.asarray(arrays["fixed_mask"], bool)
        if not np.array_equal(start[fixed], reference[fixed]):
            raise ValueError("Fixed supports must agree between shell start and reference poses")
    mesh = ShellMesh(
        reference.copy(),
        np.asarray(arrays["triangles"], np.int64).copy(),
        np.asarray(arrays["triangle_leaflet_ids"], np.int64).copy(),
        np.asarray(arrays["fixed_mask"], bool).copy(),
        chords=np.asarray(arrays["chords"], np.int64).copy(),
        chord_anchors=np.asarray(arrays["chord_anchors_m"], float).copy(),
        chord_rest_m=np.asarray(arrays["chord_rest_m"], float).copy(),
        chord_strut=np.asarray(arrays["chord_strut"], bool).copy(),
        start_vertices=None if start is None else start.copy(),
    )
    mesh.thickness_scale = np.asarray(arrays["thickness_scale"], float).copy()
    return mesh


def build_tricuspid(arrays, args, factor, *, dtype=torch.float32):
    """Tricuspid LeafletShell with the MV options of ``args`` (mitral law and preset)."""
    mesh = tricuspid_mesh(arrays)
    options = BenchOptions(
        thickness_m=args.thickness_m,
        dt_s=args.dt_s,
        damping_per_s=args.damping_per_s,
        chord_stiffness_n_per_m=500.0,
        edge_viscosity_per_s=args.edge_viscosity_per_s,
        **mitral_lock_options(args),
        contact_friction_per_s=args.contact_friction_per_s,
        contact_normal_damping_per_s=args.contact_normal_damping_per_s,
        **extension_options(args),
        **tricuspid_contact_options(args),
    )
    # Marginal strands share the 12 review bundles (MV group law, prepared per strand).
    options = replace(options, chord_marginal_ea_n=float(arrays["chord_marginal_ea_n"]))
    shell = LeafletShell(
        mesh,
        material("mitral", args),
        options,
        device=args.device,
        dtype=dtype,
        batch=1,
        modulus_factors=[factor],
    )
    radius = float(np.hypot(*np.asarray(mesh.vertices)[mesh.fixed][:, :2].T).max())
    return shell, mesh, {"orifice_radius_m": radius}


def tricuspid_contact_options(args):
    """Explicit TV-only contact experiment; old presets retain vertex contact."""
    if not getattr(args, "tricuspid_edge_contact", False):
        return {}
    result = {
        "edge_contact": True,
        "edge_self_contact": bool(getattr(args, "tricuspid_edge_self_contact", False)),
        "chord_contact": bool(getattr(args, "tricuspid_chord_contact", False)),
    }
    rings = getattr(args, "tricuspid_edge_self_contact_rings", None)
    if rings is not None:
        result["edge_self_contact_rings"] = rings
    return result


def build_ring_mitral(arrays, args, factor):
    """Ring-refit mitral LeafletShell (``right_valves_prepare(left=True)``) with exactly the
    MV options of ``shell_bench.build`` for ``args`` (same law, chords and dtype)."""
    mesh = tricuspid_mesh(arrays)
    options = BenchOptions(
        thickness_m=args.thickness_m,
        dt_s=args.dt_s,
        damping_per_s=args.damping_per_s,
        chord_stiffness_n_per_m=500.0,
        edge_viscosity_per_s=args.edge_viscosity_per_s,
        **mitral_lock_options(args),
        contact_friction_per_s=args.contact_friction_per_s,
        contact_normal_damping_per_s=args.contact_normal_damping_per_s,
        **valve_extension_options(args, "mitral"),
        **mitral_contact_options(args),
    )
    shell = LeafletShell(
        mesh,
        material("mitral", args),
        options,
        device=args.device,
        batch=1,
        modulus_factors=[factor],
    )
    radius = float(np.hypot(*np.asarray(mesh.vertices)[mesh.fixed][:, :2].T).max())
    return shell, mesh, {"orifice_radius_m": radius}


def pulmonary_mesh(arrays):
    mesh = ShellMesh(
        np.asarray(arrays["reference_vertices_m"], float).copy(),
        np.asarray(arrays["triangles"], np.int64).copy(),
        np.asarray(arrays["triangle_leaflet_ids"], np.int64).copy(),
        np.asarray(arrays["fixed_mask"], bool).copy(),
    )
    mesh.thickness_scale = np.asarray(arrays["vertex_thickness_m"], float) / 0.00045
    mesh.start_vertices = np.asarray(arrays["start_vertices_m"], float).copy()
    return mesh


def pulmonary_options(args, valve="pulmonary"):
    """Canonical PV physical options, shared by older and native-WORLD fixtures."""
    return BenchOptions(
        thickness_m=0.00045,
        dt_s=args.dt_s,
        damping_per_s=args.damping_per_s,
        edge_viscosity_per_s=args.edge_viscosity_per_s,
        contact_friction_per_s=args.contact_friction_per_s,
        contact_normal_damping_per_s=args.contact_normal_damping_per_s,
        wall_radius_m=None,
        wall_profile=None,
        **valve_extension_options(args, valve),
    )


def build_pulmonary(
    arrays,
    args,
    factor,
    *,
    dtype="float32",
    wall_candidates=128,
    wall_execution="static_closest_cached",
    force_execution="hybrid_fast",
    valve="pulmonary",
):
    """Pulmonary rounded LeafletShell with the AV options of ``args`` (aortic law).

    Also builds the ring-fit AV (``valve="aortic"``): ``valve`` selects the preset's
    per-valve same-leaflet exclusion override (``valve_extension_options``)."""
    from cardioforger.components.rounded_aortic_pressure_check import capped_inward_root
    from cardioforger.components.shell_rounded_input import (
        configure_rounded_attachment_contact,
    )
    from cardioforger.components.shell_wall_contact import NativeShellWall

    mesh = pulmonary_mesh(arrays)
    attached = arrays["attachment_leaflet_vertex_ids"]
    if set(attached.tolist()) != set(np.flatnonzero(mesh.fixed).tolist()) or not np.array_equal(
        mesh.vertices[attached], arrays["root_vertices_m"][arrays["attachment_root_vertex_ids"]]
    ):
        raise ValueError("Pulmonary supports must share exact root coordinates")
    # The rounded law scales thickness from the 0.45 mm AV reference; keep that convention.
    options = pulmonary_options(args, valve)
    shell = LeafletShell(
        mesh,
        material("aortic", args),
        options,
        device=args.device,
        dtype=getattr(torch, dtype),
        batch=1,
        modulus_factors=[factor],
    )
    vertices, faces, physical = capped_inward_root(
        arrays["root_vertices_m"], arrays["root_triangles"]
    )
    wall = NativeShellWall(
        vertices,
        faces,
        physical,
        device=args.device,
        dtype=shell.dtype,
        node_count=len(mesh.vertices),
        candidates=wall_candidates or None,
        closed_boundary=True,
    )
    if wall_execution != "reference":
        wall.set_execution_backend(wall_execution)
    shell.set_native_wall(wall)
    shell.rounded_force_execution = force_execution
    contact = configure_rounded_attachment_contact(shell)
    radius = float(
        np.hypot(
            *np.asarray(arrays["root_vertices_m"])[arrays["root_inlet_vertex_ids"]][:, :2].T
        ).max()
    )
    static = {key: np.asarray(arrays[key]).copy() for key in ROUNDED_KEYS}
    identity = {
        "geometry_sha256": hashlib.sha256(
            b"".join(np.ascontiguousarray(arrays[k]).tobytes() for k in sorted(ROUNDED_KEYS))
        ).hexdigest(),
        "wall": wall.reference_identity,
        "force_dtype": dtype,
        "wall_candidates": wall_candidates,
        "interleaflet_contact": contact,
        "root_frame_policy": "ring-34-bound root, cusps by root-cage mean-value coordinates",
    }
    return shell, mesh, {"orifice_radius_m": radius, "rounded_geometry": identity}, static


def preset_args(valve, device, preset):
    """Bench arguments of the MV (tricuspid) or AV (pulmonary) shell of ``preset``."""
    from cardioforger.components.shell_bench import default_args

    args = default_args("mitral" if valve in ("tricuspid", "mitral") else "aortic", device, preset)
    return replace_args(args, device=device)


def replace_args(args, **values):
    copy = type(args)(**vars(args))
    for key, value in values.items():
        setattr(copy, key, value)
    return copy


__all__ = [
    "RIGHT_VALVES",
    "build_pulmonary",
    "build_ring_mitral",
    "build_tricuspid",
    "preset_args",
    "pulmonary_mesh",
    "replace",
    "tricuspid_mesh",
]
