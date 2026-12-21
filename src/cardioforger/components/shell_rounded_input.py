"""Strict opt-in rounded shell archive input; never regenerate its material mesh."""

import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from cardioforger.components.leaflet_shell import BenchOptions, LeafletShell
from cardioforger.components.rounded_aortic_pressure_check import (
    capped_inward_root,
    load_mesh,
)
from cardioforger.components.shell_bench import material, valve_extension_options
from cardioforger.components.shell_wall_contact import NativeShellWall
from cardioforger.valves.shell_annular_refit import positive_roll_matrix

ROOT_KEYS = (
    "root_vertices_m",
    "root_triangles",
    "root_inlet_vertex_ids",
    "root_outlet_vertex_ids",
    "attachment_leaflet_vertex_ids",
    "attachment_root_vertex_ids",
    "basal_leaflet_vertex_ids",
    "basal_root_vertex_ids",
)


def validate_rounded_input(geometry, mesh, placement):
    """Reject double-refit, wrong phase, unseated supports and invalid source data."""
    expected = positive_roll_matrix(129.55748132074328)
    correction = (placement or {}).get("aortic", {})
    if not np.allclose(correction.get("rotation", np.eye(3)), expected, atol=1e-12, rtol=0):
        raise ValueError(
            "Rounded aortic geometry requires positive 129.55748132074328 degree placement"
        )
    if np.any(np.asarray(correction.get("translation_m", [0, 0, 0])) != 0):
        raise ValueError("Rounded aortic geometry requires native annular center")
    for values in (
        mesh.vertices,
        mesh.start_vertices,
        geometry["open_vertices_m"],
        geometry["root_vertices_m"],
        geometry["vertex_thickness_m"],
    ):
        if not np.isfinite(values).all():
            raise ValueError("Rounded geometry must be finite")
    if np.any(geometry["vertex_thickness_m"] <= 0):
        raise ValueError("Rounded thickness must be positive")
    attached = geometry["attachment_leaflet_vertex_ids"]
    roots = geometry["attachment_root_vertex_ids"]
    if set(attached) != set(np.flatnonzero(mesh.fixed)):
        raise ValueError("All fixed supports require exact root correspondence")
    for pose in (mesh.vertices, mesh.start_vertices, geometry["open_vertices_m"]):
        if not np.array_equal(pose[attached], geometry["root_vertices_m"][roots]):
            raise ValueError("Rounded supports must share exact root coordinates")
    basal = geometry["basal_leaflet_vertex_ids"]
    root_basal = geometry["basal_root_vertex_ids"]
    if (
        len(basal) != 3
        or not mesh.fixed[basal].all()
        or not np.isin(root_basal, geometry["root_inlet_vertex_ids"]).all()
    ):
        raise ValueError("Three fixed basal supports must be seated in inlet ring")
    if not np.array_equal(mesh.vertices[basal], geometry["root_vertices_m"][root_basal]):
        raise ValueError("Basal inlet seating differs")


MAIN_ROOT5_AORTIC_FINGERPRINT = "c6a11c35028fa2ccd20395f842fcccf5c60b4d4b1fb33491c7c56870d7e5e1eb"


def prepared_rounded_identity(path):
    """Bind this bounded contract to its recorded prepared AV definition.

    A root-continuity mesh carries the same definition re-indexed to its nodes with unmoved aortic
    attachments; it is accepted through its recorded source fingerprint.
    """
    path = Path(path)
    before = hashlib.sha256(path.read_bytes()).hexdigest()
    with np.load(path, allow_pickle=False) as saved:
        metadata = json.loads(str(saved["metadata"]))
    provenance = metadata.get("provenance", {})
    registration = provenance.get("aortic_root", {}).get("shell_registration", {})
    root5 = metadata.get("fingerprint") == MAIN_ROOT5_AORTIC_FINGERPRINT
    root6 = (
        provenance.get("root_continuity_source_fingerprint") == MAIN_ROOT5_AORTIC_FINGERPRINT
        and "root_continuity_reindex" in provenance
    )
    if registration.get("template_roll_deg") != 129.55748132074328 or not (root5 or root6):
        raise ValueError("Rounded archive requires its main-root5 prepared aortic definition")
    if hashlib.sha256(path.read_bytes()).hexdigest() != before:
        raise ValueError("Prepared aortic definition changed during read")
    return {
        "sha256": before,
        "fingerprint": metadata["fingerprint"],
        "contract": "main-root5-rounded-aortic",
        **({"root_continuity_source_fingerprint": MAIN_ROOT5_AORTIC_FINGERPRINT} if root6 else {}),
    }


# Recorded as ``target_policy`` in the physical identity of every rounded-root checkpoint; the
# string keeps its earlier spelling so existing identities stay valid.
CONTACT_TARGET_POLICY = "mixed-target"


def configure_rounded_attachment_contact(shell):
    """Target coverage of the rounded-root interleaflet contact; energy law unchanged.

    Fixed query vertices and all-fixed target faces are excluded, but a free vertex may react
    against a face with some free corners. Apply before CUDA graph capture, then refresh
    candidates normally. This does not add edge-edge contact or continuous collision detection.
    """
    mask = shell.vertex_leaflet[:, None] != shell.leaflet[None, :]
    mask &= ~shell.fixed[:, None]
    attached = shell.fixed[shell.tri]
    excluded = attached.all(1)
    mask &= ~excluded[None, :]
    shell.contact_mask.copy_(mask)
    shell.has_contact = bool(mask.any())
    shell.candidate_valid.zero_()
    return {"law": "interleaflet-vertex-projection-v1", "target_policy": CONTACT_TARGET_POLICY}


def build_rounded_input(
    path,
    args,
    factor,
    placement,
    dtype="float64",
    wall_candidates=128,
    *,
    wall_execution="reference",
    force_execution="reference",
):
    if force_execution not in (
        "reference",
        "hybrid",
        "hybrid_fast",
        "hybrid_device",
        "hybrid_device_bp",
        "hybrid_fused",
        "hybrid_interval",
    ):
        raise ValueError("Unknown rounded aortic force execution")
    path = Path(path)
    source_hash = hashlib.sha256(path.read_bytes()).hexdigest()
    geometry, mesh = load_mesh(path, "closed")
    # Candidate archives own their true start; it must not be replaced by reference.
    mesh.start_vertices = geometry["start_vertices_m"].copy()
    validate_rounded_input(geometry, mesh, placement)
    if dtype not in ("float32", "float64"):
        raise ValueError("Rounded graph dtype must be float32 or float64")
    if wall_candidates < 0:
        raise ValueError("Wall candidate count must be nonnegative")
    options = BenchOptions(
        thickness_m=args.thickness_m,
        dt_s=args.dt_s,
        damping_per_s=args.damping_per_s,
        edge_viscosity_per_s=args.edge_viscosity_per_s,
        contact_friction_per_s=args.contact_friction_per_s,
        contact_normal_damping_per_s=args.contact_normal_damping_per_s,
        wall_radius_m=None,
        wall_profile=None,
        **valve_extension_options(args, "aortic"),
    )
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
        geometry["root_vertices_m"], geometry["root_triangles"]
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
    contact_identity = configure_rounded_attachment_contact(shell)
    if hashlib.sha256(path.read_bytes()).hexdigest() != source_hash:
        raise ValueError("Rounded input archive changed during construction")
    identity = {
        "archive_sha256": source_hash,
        "wall": wall.reference_identity,
        "start_sha256": hashlib.sha256(mesh.start_vertices.tobytes()).hexdigest(),
        "force_dtype": dtype,
        "wall_candidates": wall_candidates,
        "registration_roll_deg": 129.55748132074328,
        "root_frame_policy": "same-local-registration-as-aortic-shell",
        "case_contract": "main-root5-rounded-aortic",
        "interleaflet_contact": contact_identity,
    }
    static = {key: geometry[key].copy() for key in ROOT_KEYS}
    return shell, mesh, {"orifice_radius_m": 0.0124, "rounded_geometry": identity}, static
