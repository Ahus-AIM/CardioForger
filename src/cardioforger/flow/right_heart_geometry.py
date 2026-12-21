"""Valve-free RA--TV--RV connected prescribed-wall geometry (the right-heart twin of the left).

Mirrors ``connected_flow_geometry.prepare_connected_replay``: the original tricuspid caps of the
RV and RA surfaces are removed and replaced by the *existing* lateral boundary of the native
material-36 block (an explicit assumed-fluid connector, as the mitral block 37 is on the left).
External ports are the pulmonary-valve cap on the RV (group 2) and the two caval inlet caps on the
RA (groups 4, 5). The result is an ordinary ``ConnectedReplay`` whose provenance lists the external
group ids ``[2, 4, 5]``, so every downstream validator, boundary class and profile builder
applies.

Port flows (``hydraulic_flows_m3_s`` columns = outlet, AV-valve reference, total inlet) come
from the lumped circulation saved with each source frame: pulmonary-valve flow
``circulation[10]``, tricuspid flow ``circulation[9]`` (ml/s) and venous return as the RA volume
rate plus tricuspid flow. The boundary class closes the remaining mass residual over the
external caps exactly as on the left.
All operations here are CPU preparation; fluid stepping belongs to the solver.
"""

from pathlib import Path

import numpy as np

from cardioforger.core.beat_record import open_source_run, source_digests
from cardioforger.core.hashing import file_sha256
from cardioforger.flow.coarse_flow_geometry import (
    _components,
    _keys,
    _owners,
    _rim,
    _vein_cap_masks,
)
from cardioforger.flow.connected_flow_geometry import (
    ConnectedReplay,
    _face_keys,
    material_block_boundary,
    validate_closed_genus_zero,
)
from cardioforger.flow.vortical_geometry import _triangles

RIGHT_EXTERNAL_GROUP_IDS = (2, 4, 5)
FIRST_STUB_INLET_GROUP_ID = 6  # first RA inlet of the coronary venous cap surface, one per disk
RV_SURFACE, RA_SURFACE = 130, 132
TRICUSPID_MATERIAL, PULMONARY_MATERIAL, CLOSURE_MATERIAL = 36, 34, 38
RA_VEIN_CAP_SURFACES = (181, 182)  # cell-less caps of open vein mouths, owner 38 by convention
# Cell-less caps of the coronary venous mouths (CT main mesh v5: the end of the passive coronary
# sinus stub and the two small vein bores, three disks of 6-8 faces, all in the RA surface under
# one surface id). Optional: a case without it keeps the two caval inlets and groups 2, 4, 5.
RA_CORONARY_CAP_SURFACE = 187
# A coronary venous mouth that spans fewer voxels of the default 1.5 mm replay grid than this stays
# a wall of the flow domain (its cap is a closed face of the cavity, moving with its rim) instead
# of an inlet: the cap cannot carry a resolved inflow profile (same kind of rule as
# PULMONARY_DISK_MIN_VOXELS; measured on case 250 v5: mouths of 3.2 and 4.1 mm2 against 56 mm2
# for the stub end and 240-330 mm2 for the caval caps).
CORONARY_INLET_MIN_VOXELS = 4
CORONARY_INLET_VOXEL_M = 1.5e-3
RV_OWNERS, RA_OWNERS = {30, 31, 34, 36}, {32, 36, 38}
ORIFICE_SURFACES = (172, 174)
PULMONARY_PORT = "auto"
TRUNK_LUMEN_SURFACE, TRUNK_PORT_SURFACE = 178, 177
PULMONARY_DISK_MIN_VOXELS = 150
PULMONARY_DISK_VOXEL_M = 1.5e-3
RIGHT_PORT_NAMES = {
    1: "RV_TV",
    2: "RV_pulmonary_outlet",
    3: "RA_TV",
    4: "RA_inlet_1",
    5: "RA_inlet_2",
    6: "RA_coronary_vein_mouth_1",
    7: "RA_coronary_vein_mouth_2",
    8: "RA_coronary_vein_mouth_3",
}


def right_vein_cap_surfaces(surface_ids):
    """Cell-less RA inlet cap surface ids of a case, in group order (the caval caps first).

    The caval caps are required together (``_vein_cap_masks`` refuses a partial set); the
    coronary venous cap surface follows them when the case has it. Each caval cap is one
    disk (groups 4, 5); the coronary surface is one inlet per connected disk (groups 6 up).
    """
    ids = np.asarray(surface_ids)
    if (ids == RA_CORONARY_CAP_SURFACE).any() and (ids == RA_VEIN_CAP_SURFACES[0]).any():
        return (*RA_VEIN_CAP_SURFACES, RA_CORONARY_CAP_SURFACE)
    return RA_VEIN_CAP_SURFACES


def right_external_group_ids(groups):
    """Port group ids of the right heart as built: 2, 4, 5 and every stub inlet group present."""
    present = set(np.unique(groups).tolist())
    return (
        *RIGHT_EXTERNAL_GROUP_IDS,
        *sorted(g for g in present if g >= FIRST_STUB_INLET_GROUP_ID),
    )


def right_heart_flows(circulation, positions, velocities, ra_faces, tricuspid_faces=None):
    """Per-frame (pulmonary outlet, tricuspid reference, venous inlet) in m3/s.

    Venous return is the exact RA volume rate (closed RA surface, nodal velocity) plus the tricuspid
    flow, so the RA mass balance holds by construction; circulation entries are in ml/s.
    """
    flows = []
    for state, position, velocity in zip(circulation, positions, velocities, strict=True):
        _, vector, _ = _triangles(position, ra_faces)
        ra_rate = float(np.einsum("ij,ij->", velocity[ra_faces].mean(1), vector))
        tricuspid = float(state[9]) * 1e-6
        flows.append((float(state[10]) * 1e-6, tricuspid, ra_rate + tricuspid))
    return np.asarray(flows)


def prepare_right_heart_replay(source_directory, *, case_path=None, record=None, validate=True):
    """Prepare exact RA/RV source boundaries joined through the native tricuspid block.

    ``validate=False``: see ``connected_flow_geometry.prepare_connected_replay``.
    """
    source = Path(source_directory).resolve()
    if case_path is None:
        case_path = source.parent / "passive-valves-v6/source-case/case.npz"
    case_path = Path(case_path).resolve()
    case_digest = file_sha256(case_path)
    record = record if record is not None else open_source_run(source)
    if len(record) < 2:
        raise ValueError("At least two accepted source frames are required")
    with np.load(case_path, allow_pickle=False) as case:
        cells, tags = case["cells"], case["parameters"][:, 10].astype(int)
        native_reference = case["initial_position"]
        native_surface, surface_ids = case["triangles"], case["surface_ids"]
    reference = next(iter(record.iter_arrays(("position",))))["position"].astype(np.float64)
    if reference.shape != native_reference.shape:
        raise ValueError("Source frame and native mechanics case node identities disagree")

    orifice = np.isin(ORIFICE_SURFACES, surface_ids).all()
    if orifice:
        (
            selected,
            faces,
            chambers,
            groups,
            faces_global,
            out_groups,
            regions,
            source_owners,
            caps,
            block,
            side,
            rv_faces,
            ra_faces,
            disk_faces,
            pulmonary_port,
        ) = _orifice_right_parts(cells, tags, native_surface, surface_ids, reference)
    else:
        selected = np.flatnonzero(np.isin(surface_ids, (RV_SURFACE, RA_SURFACE)))
        faces = native_surface[selected]
        chambers = np.where(surface_ids[selected] == RV_SURFACE, 0, 1).astype(np.int64)
        owners = _owners(cells, tags, faces, len(reference))
        if set(owners[chambers == 0]) != RV_OWNERS or set(owners[chambers == 1]) != RA_OWNERS:
            raise ValueError(
                "Source cavity cap owners differ from the inspected Karlsruhe right heart"
            )
        groups = np.zeros(len(faces), dtype=np.int64)
        for group, chamber, material in ((1, 0, TRICUSPID_MATERIAL), (3, 1, TRICUSPID_MATERIAL)):
            mask = (chambers == chamber) & (owners == material)
            if len(_components(faces[mask])) != 1:
                raise ValueError("Source tricuspid cap is not one connected disk")
            groups[mask] = group
        outlet = (chambers == 0) & (owners == PULMONARY_MATERIAL)
        if len(_components(faces[outlet])) != 1:
            raise ValueError("Source pulmonary-valve cap is not one connected disk")
        groups[outlet] = 2
        inlet_indices = np.flatnonzero((chambers == 1) & (owners == CLOSURE_MATERIAL))
        components = _components(faces[inlet_indices])
        components.sort(key=lambda component: int(selected[inlet_indices[component]].min()))
        if len(components) != 2:
            raise ValueError("Expected two distinct source RA caval closure-cap inlet disks")
        for group, component in enumerate(components, 4):
            groups[inlet_indices[component]] = group

        block, block_owner = material_block_boundary(
            native_reference, cells, np.flatnonzero(tags == TRICUSPID_MATERIAL)
        )
        caps = tuple(faces[groups == group] for group in (1, 3))
        cap_keys = set(_face_keys(np.concatenate(caps)))
        if not cap_keys.issubset(set(_face_keys(block))):
            raise ValueError(
                "Original paired TV caps must be exact native material36 boundary faces"
            )
        side_mask = np.array([key not in cap_keys for key in _face_keys(block)])
        side, side_owner = block[side_mask], block_owner[side_mask]
        keep = ~np.isin(groups, (1, 3))
        faces_global = np.concatenate((faces[keep], side))
        out_groups = np.r_[groups[keep], np.zeros(len(side), dtype=np.int64)]
        regions = np.r_[chambers[keep], np.full(len(side), 2)]
        source_owners = np.r_[np.full(keep.sum(), -1), side_owner]
    chamber_nodes = np.unique(faces)
    extra = np.setdiff1d(np.unique(faces_global), chamber_nodes)
    node_ids = np.r_[chamber_nodes, extra]
    to_local = np.full(len(reference), -1, dtype=np.int64)
    to_local[node_ids] = np.arange(len(node_ids))
    native_lookup = {key: index for index, key in enumerate(_face_keys(native_surface))}
    source_triangles = np.array(
        [native_lookup.get(key, -1) for key in _face_keys(faces_global)], dtype=np.int64
    )
    if not orifice:
        rv_faces, ra_faces = faces[chambers == 0], faces[chambers == 1]

    times, positions, velocities, circulation = [], [], [], []
    for frame in record.iter_arrays(("position", "velocity", "circulation")):
        if frame["circulation"] is None:
            raise KeyError("Source frame has no exported circulation state")
        times.append(frame["time_s"])
        positions.append(frame["position"])
        velocities.append(frame["velocity"])
        circulation.append(frame["circulation"])
    digests = source_digests(record, source)
    flows = right_heart_flows(circulation, positions, velocities, ra_faces)
    local = np.asarray
    replay = ConnectedReplay(
        source_node_ids=node_ids,
        reference_nodes_m=reference[node_ids],
        boundary_triangles=to_local[faces_global],
        boundary_group_ids=out_groups,
        boundary_region_ids=regions,
        boundary_source_triangle_ids=source_triangles,
        boundary_source_tetrahedron_ids=source_owners,
        original_mv_triangles=tuple(to_local[cap] for cap in caps),
        original_chamber_triangles=(to_local[rv_faces], to_local[ra_faces]),
        connector_boundary_triangles=to_local[block],
        times_s=local(times),
        source_positions_m=local([p[node_ids] for p in positions]),
        source_velocities_m_s=local([v[node_ids] for v in velocities]),
        hydraulic_flows_m3_s=flows,
        provenance={
            "identity": "exact-native-right-heart-connected-prescribed-wall-v1",
            "side": "right",
            "aortic_root": {"included": False},
            "units": "m, s; outward relative external port Q in m3/s",
            "source_directory": str(source),
            "source_case_path": str(case_path),
            "source_case_sha256": case_digest,
            "source_frame_sha256": digests,
            "reference_positions": "First accepted source frame, not undeformed mechanics",
            "original_source_node_count": len(chamber_nodes),
            "added_global_source_node_ids": extra.tolist(),
            "connector_material_id": TRICUSPID_MATERIAL,
            "connector_tetrahedron_count": int(np.sum(tags == TRICUSPID_MATERIAL)),
            "connector_lateral_triangle_count": len(side),
            **(
                {
                    "root_continuity": (
                        "Hollow annuli: the connector is the tricuspid ring lumen (tunnel faces, "
                        "orifice disk 172, virtual RV-side section); the pulmonary outlet is the "
                        + {
                            "disk+ring": "pulmonary orifice disk 174 plus the RV faces of the "
                            "hollow pulmonary ring (the former solid-block cap)",
                            "disk": "pulmonary orifice disk 174",
                            "trunk": "trunk outlet port 177 at the end of the pulmonary trunk "
                            "lumen 178 (disk 174 interior)",
                        }[pulmonary_port["mode"]]
                    ),
                    "pulmonary_port": pulmonary_port,
                    **(
                        {"pulmonary_trunk": pulmonary_port["trunk"]}
                        if pulmonary_port["mode"] == "trunk"
                        else {"port_disk_faces": {"2": to_local[disk_faces].tolist()}}
                    ),
                }
                if orifice
                else {}
            ),
            "external_port_group_ids": list(right_external_group_ids(out_groups)),
            "port_names": {
                str(k): v
                for k, v in RIGHT_PORT_NAMES.items()
                if k < FIRST_STUB_INLET_GROUP_ID or k in out_groups
            },
            "region_names": ["RV", "RA", "assumed_fluid_connector"],
            "motion": (
                "C1 cubic Hermite exact accepted source positions and velocities; "
                "analytic derivative"
            ),
            "connection": (
                "Remove both original TV caps; add exact existing outward material36 lateral "
                "annulus; no invented faces or node resampling"
            ),
            "model_assumption": (
                "Original solid tricuspid-block space is NEW assumed FLUID connector; original "
                "prescribed mechanics unchanged; added volume/storage separately counted"
            ),
            "hydraulic_flows": (
                "Columns pulmonary-valve outlet, tricuspid reference, venous inlet in m3/s from "
                "the saved lumped circulation (states 10, 9) and the exact RA volume rate; the "
                "tricuspid flow is not a boundary condition; external ports need explicit "
                "global source-volume closure"
            ),
            "leaflets": (
                "VALVE-FREE connected passage; tricuspid/pulmonary leaflet sealing, contact and "
                "coaptation UNVALIDATED; pulmonary outlet is cut at the valve plane"
            ),
            "limitations": (
                "One-way prescribed-wall model, not full FSI or a measured lumen. Oriented "
                "manifold and positive volumes do not certify global absence of self-intersection."
            ),
        },
    )
    validate_closed_genus_zero(replay.boundary_triangles)
    _rim(replay.boundary_triangles[replay.boundary_group_ids == 2])
    if orifice:
        from cardioforger.flow.connected_flow_geometry import refine_rim_only_ports

        replay = refine_rim_only_ports(replay)
    if not validate:
        return replay
    from cardioforger.flow.connected_flow_geometry import with_validation

    return with_validation(replay)


def pulmonary_port_mode(disk_area_m2, rule=None):
    """Replay pulmonary outlet choice for an orifice disk of ``disk_area_m2`` (see
    ``PULMONARY_PORT``)."""
    rule = PULMONARY_PORT if rule is None else rule
    voxels = disk_area_m2 / PULMONARY_DISK_VOXEL_M**2
    mode = rule
    if rule == "auto":
        mode = "disk" if voxels >= PULMONARY_DISK_MIN_VOXELS else "disk+ring"
    if mode not in ("disk", "disk+ring"):
        raise ValueError(f"Unknown pulmonary port rule: {rule}")
    return {
        "mode": mode,
        "rule": rule,
        "disk_area_mm2": disk_area_m2 * 1e6,
        "disk_voxels_at_1p5_mm": voxels,
        "minimum_voxels_for_disk_alone": PULMONARY_DISK_MIN_VOXELS,
    }


def _trunk_parts(
    faces_global, groups, regions, owners, rv_faces, disk, native_surface, surface_ids, reference
):
    """Join the pulmonary trunk lumen (178) and port (177) to the RV region (left-heart twin:
    ``connected_flow_geometry._orifice_left_parts`` with the aortic root)."""
    from cardioforger.flow.connected_flow_geometry import _main_lumen

    lumen = native_surface[surface_ids == TRUNK_LUMEN_SURFACE]
    port = native_surface[surface_ids == TRUNK_PORT_SURFACE]
    lumen, closing_main, pockets = _main_lumen(
        lumen, np.concatenate((port, disk[:, ::-1])), reference
    )
    n_port = len(port)
    if not closing_main[:n_port].all():
        raise ValueError("The trunk outlet port is not on the main trunk lumen")
    if not closing_main[n_port:].all():
        raise ValueError("Part of the pulmonary disk is not on the main trunk lumen")
    retain = groups != 2
    faces_global = np.concatenate((faces_global[retain], lumen, port))
    groups = np.r_[groups[retain], np.zeros(len(lumen), int), np.full(len(port), 2)]
    regions = np.r_[regions[retain], np.zeros(len(lumen) + len(port), int)]
    owners = np.r_[owners[retain], np.full(len(lumen) + len(port), -1)]
    disk_keys = set(_face_keys(disk))
    not_disk = np.array([key not in disk_keys for key in _face_keys(rv_faces)])
    rv_faces = np.concatenate((rv_faces[not_disk], lumen, port))
    validate_closed_genus_zero(rv_faces)
    record = {
        "included": True,
        "geometry": "Pulmonary trunk lumen (surface 178) and outlet port (177)",
        "distal_port": "Group2 is the trunk outlet port (surface 177)",
        "proximal_PV_section": "Pulmonary orifice disk removed from the external boundary",
        "RV_control_volume": "RV plus the pulmonary root and trunk lumen",
        "leaflet_obstacles": False,
        "lumen_assumption": "Blood lumen of the trunk wall (material 40), measured by the mesh",
        "lumen_pockets_excluded": pockets,
        "native_source_surface": True,
        "lumen_coarsening": {"applied": False, "facets_before": len(lumen)},
    }
    return faces_global, groups, regions, owners, rv_faces, record


def _orifice_right_parts(
    cells, tags, native_surface, surface_ids, reference, *, include_trunk=True
):
    """Right-heart parts for hollow annuli with orifice disks."""
    from cardioforger.flow.connected_flow_geometry import orifice_ring_connector

    selected = np.flatnonzero(np.isin(surface_ids, (RV_SURFACE, RA_SURFACE)))
    faces = native_surface[selected]
    chambers = np.where(surface_ids[selected] == RV_SURFACE, 0, 1).astype(np.int64)
    keys = _face_keys(faces)
    tri_keys = set(_face_keys(native_surface[surface_ids == 172]))
    pul_keys = set(_face_keys(native_surface[surface_ids == 174]))
    tri_disk = np.array([k in tri_keys for k in keys])
    pul_disk = np.array([k in pul_keys for k in keys])
    cap_masks = _vein_cap_masks(
        _keys(faces, len(reference)),
        native_surface,
        surface_ids,
        right_vein_cap_surfaces(surface_ids),
        len(reference),
    )
    in_cap = np.any(cap_masks, axis=0) if cap_masks else np.zeros(len(faces), bool)
    tissue = ~(tri_disk | pul_disk | in_cap)
    owners = np.zeros(len(faces), dtype=np.int64)
    owners[tissue] = _owners(cells, tags, faces[tissue], len(reference))
    owners[tri_disk] = TRICUSPID_MATERIAL
    owners[pul_disk] = PULMONARY_MATERIAL
    owners[in_cap] = CLOSURE_MATERIAL
    groups = np.zeros(len(faces), dtype=np.int64)
    for group, mask in (
        (1, (chambers == 0) & tri_disk),
        (3, (chambers == 1) & tri_disk),
        (2, (chambers == 0) & pul_disk),
    ):
        if not mask.any() or len(_components(faces[mask])) != 1:
            raise ValueError(f"Orifice disk group {group} is not one connected disk")
        groups[mask] = group
    disk_faces = faces[(chambers == 0) & pul_disk]
    p = reference[disk_faces]
    disk_area = float(
        np.linalg.norm(np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]), axis=1).sum() / 2
    )
    trunk = (
        include_trunk and TRUNK_LUMEN_SURFACE in surface_ids and TRUNK_PORT_SURFACE in surface_ids
    )
    pulmonary_port = (
        {"mode": "trunk", "disk_area_mm2": disk_area * 1e6}
        if trunk
        else pulmonary_port_mode(disk_area)
    )
    mode = pulmonary_port["mode"]
    if mode == "disk+ring":
        ring = (chambers == 0) & tissue & (owners == PULMONARY_MATERIAL)
        candidate = np.flatnonzero(ring | (groups == 2))
        for component in _components(faces[candidate]):
            members = candidate[component]
            if (groups[members] == 2).any():
                groups[members] = 2
        if len(_components(faces[groups == 2])) != 1:
            raise ValueError("Pulmonary disk and ring do not form one outlet")
    if cap_masks:
        next_group = 4
        for surface, mask in zip(right_vein_cap_surfaces(surface_ids), cap_masks, strict=True):
            if np.any(chambers[mask] != 1):
                raise ValueError("A vein cap is not part of the RA surface")
            members = np.flatnonzero(mask)
            disks = _components(faces[members])
            if surface == RA_CORONARY_CAP_SURFACE:
                # one inlet per disk, ordered by the lowest source face of the disk
                disks.sort(key=lambda disk: int(selected[members[disk]].min()))
                next_group = FIRST_STUB_INLET_GROUP_ID
            elif len(disks) != 1:
                raise ValueError("A vein cap is not one connected disk of the RA surface")
            for disk in disks:
                if surface == RA_CORONARY_CAP_SURFACE:
                    tri = reference[faces[members[disk]]]
                    area = (
                        np.linalg.norm(
                            np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1
                        ).sum()
                        / 2
                    )
                    if area < CORONARY_INLET_MIN_VOXELS * CORONARY_INLET_VOXEL_M**2:
                        continue  # unresolved mouth: stays a wall (group 0)
                groups[members[disk]] = next_group
                next_group += 1
    else:
        inlet_indices = np.flatnonzero((chambers == 1) & (owners == CLOSURE_MATERIAL))
        components = _components(faces[inlet_indices])
        components.sort(key=lambda component: int(selected[inlet_indices[component]].min()))
        if len(components) != 2:
            raise ValueError("Expected two distinct source RA caval closure-cap inlet disks")
        for group, component in enumerate(components, 4):
            groups[inlet_indices[component]] = group
    rv = chambers == 0
    tunnel_rv, section, block = orifice_ring_connector(
        faces[rv], owners[rv], groups[rv] == 1, TRICUSPID_MATERIAL, reference
    )
    tunnel = np.zeros(len(faces), bool)
    tunnel[np.flatnonzero(rv)[tunnel_rv]] = True
    caps = (section, faces[groups == 3])
    keep = ~np.isin(groups, (1, 3))
    faces_global = faces[keep]
    out_groups = groups[keep]
    regions = np.where(tunnel[keep], 2, chambers[keep])
    source_owners = np.full(keep.sum(), -1)
    rv_faces = np.concatenate([faces[rv & ~tunnel & (groups != 1)], section])
    ra_faces = faces[chambers == 1]
    if trunk:
        faces_global, out_groups, regions, source_owners, rv_faces, trunk_record = _trunk_parts(
            faces_global,
            out_groups,
            regions,
            source_owners,
            rv_faces,
            disk_faces,
            native_surface,
            surface_ids,
            reference,
        )
        pulmonary_port["trunk"] = trunk_record
    return (
        selected,
        faces,
        chambers,
        groups,
        faces_global,
        out_groups,
        regions,
        source_owners,
        caps,
        block,
        faces[tunnel],
        rv_faces,
        ra_faces,
        disk_faces,
        pulmonary_port,
    )
